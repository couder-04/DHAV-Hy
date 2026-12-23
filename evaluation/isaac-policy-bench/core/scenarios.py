"""Expands configs/run.yaml scenarios (sweeps, cases, $variables) into concrete episodes. Pure Python."""

from __future__ import annotations

import copy
import itertools
import re

GROUND_MODEL_KEYS = ("compliant_contact", "viscous_drag", "suction", "sinkage")


def _subst(obj, vars_: dict):
    """Replace "$name" strings (whole-string) and "...$name..." (inside a string) recursively."""
    if isinstance(obj, str):
        m = re.fullmatch(r"\$(\w+)", obj)
        if m:
            if m.group(1) not in vars_:
                raise KeyError(f"unknown variable ${m.group(1)} (known: {sorted(vars_)})")
            return vars_[m.group(1)]
        return re.sub(r"\$(\w+)", lambda mm: str(vars_[mm.group(1)]), obj)
    if isinstance(obj, list):
        return [_subst(x, vars_) for x in obj]
    if isinstance(obj, dict):
        return {k: _subst(v, vars_) for k, v in obj.items()}
    return obj


def _resolve_sweep(sweep: dict, field_cfg: dict) -> dict:
    out = {}
    for k, v in sweep.items():
        if v == "from_field_presets":
            v = list(field_cfg["presets"])
        elif v == "from_field_rolling_presets":
            v = list(field_cfg["rolling_presets"])
        elif v == "from_field_sweeps.rolling_resistance_m":
            v = [float(d["m"]) for d in field_cfg["sweeps"]["rolling_resistance"]]       # metres, the internal unit
        elif isinstance(v, str) and v.startswith("from_field_sweeps."):
            v = list(field_cfg["sweeps"][v.split(".", 1)[1]])
        out[k] = v
    return out


def compile_schedule(segments: list[dict]) -> dict:
    """Segments -> a timeline: command intervals, push events, total length, and the finish-gated command interval."""
    t = 0.0
    cmds, pushes, gated = [], [], None
    for s in segments:
        if "stand" in s:
            d = float(s["stand"])
            cmds.append((t, t + d, (0.0, 0.0, 0.0)))
            t += d
        elif "cmd" in s:
            d = float(s["dur"])
            cmd = tuple(float(x) for x in s["cmd"])
            if len(cmd) != 3:
                raise ValueError(f"cmd must have 3 numbers, got {s['cmd']}")
            cmds.append((t, t + d, cmd))
            if s.get("until_finish"):
                gated = (t, t + d)
            t += d
        elif "push" in s:
            pushes.append((t + float(s.get("at", 0.0)), tuple(float(x) for x in s["push"])))
        else:
            raise ValueError(f"unknown schedule segment {s}")
    return {"cmds": cmds, "pushes": pushes, "total_s": t, "finish_gated": gated}


def command_at(timeline: dict, t: float) -> tuple[float, float, float]:
    for a, b, c in timeline["cmds"]:
        if a <= t < b:
            return c
    return (0.0, 0.0, 0.0)


def _ground_flags(base: dict, spec) -> dict:
    flags = {k: bool(base.get(k, False)) for k in GROUND_MODEL_KEYS}
    if spec is None:
        return flags
    if spec == "none":
        return {k: False for k in GROUND_MODEL_KEYS}
    if spec == "all":
        return {k: True for k in GROUND_MODEL_KEYS}
    if spec in GROUND_MODEL_KEYS:
        flags = {k: False for k in GROUND_MODEL_KEYS}
        flags[spec] = True
        return flags
    raise ValueError(f"unknown ground model spec {spec!r}")


def expand(run_cfg: dict, field_cfg: dict, only: set[str] | None = None) -> list[dict]:
    episodes = []
    for sc in run_cfg["scenarios"]:
        if only and sc["name"] not in only:
            continue
        sweep = _resolve_sweep(sc.get("sweep", {}), field_cfg)
        combos = [dict(zip(sweep, vals)) for vals in itertools.product(*sweep.values())] if sweep else [{}]
        cases = sc.get("cases") or [{}]
        for combo in combos:
            for case in cases:
                vars_ = {**combo, **{k: v for k, v in case.items()}}
                label = str(case.get("label") or "_".join(f"{k}={v}" for k, v in combo.items()) or "default")
                spec = _subst(copy.deepcopy({k: v for k, v in sc.items() if k not in ("sweep", "cases", "name")}), vars_)
                episodes.append({
                    "scenario": sc["name"], "label": label, "vars": vars_,
                    "material": spec["surface"]["material"], "overrides": spec["surface"].get("overrides", {}) or {},
                    "slope_deg": float(spec.get("ground_slope_deg", field_cfg.get("ground_slope_deg", 0.0))),
                    "ground_models": _ground_flags(run_cfg.get("ground_models", {}), spec.get("ground_models")),
                    "dash": bool(spec.get("dash", False)), "timeline": compile_schedule(spec["schedule"]),
                })
    return episodes

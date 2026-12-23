"""Spec section 6 reward defaults on the starter task, plus the override layer.

The section-6 table (names, groups, weights, formulas) lives in
``envsuite.rewards.REWARD_TERMS`` (the suite logs the same terms per step).
``TASK_NAMES`` maps each section-6 name onto the starter task's reward term;
``None`` = the task has no such term (a warning is emitted when its weight is
non-zero; add the term in the experiment's ``policy.py`` ``configure_env``).

config.yaml:

    reward_preset: section6   # section6 (default) | task  (task = the task's own weights)
    rewards:                  # applied after the preset; section-6 or task names
      track_yaw_rate: 1.2                     # weight only
      base_height_l2: {weight: -4.0, params: {...}}
"""

from __future__ import annotations

import inspect
import os
from typing import Any

TASK_NAMES: dict[str, str | None] = {
    "track_lin_vel_x_exp": "track_lin_vel_x",
    "track_lin_vel_x_lin": "track_lin_vel_x_lin",
    "track_lin_vel_y_exp": "track_lin_vel_y",
    "track_lin_vel_y_lin": "track_lin_vel_y_lin",
    "track_planar_vel_1s": "track_avg_lin_vel_xy",
    "track_yaw_rate": "track_ang_vel_z",
    "progress": "directional_progress",
    "lin_vel_z_l2": "lin_vel_z",
    "ang_vel_xy_l2": "ang_vel_xy",
    "orientation_l2": "flat_orientation",
    "base_height_l2": "base_height",
    "leg_torque_l2": "joint_torques",
    "leg_action_rate_l2": "action_rate",
    "leg_action_acc_l2": "smoothness",
    "wheel_action_rate_l2": "wheel_action_rate",
    "wheel_action_acc_l2": "wheel_action_smoothness",
    "mech_power": "mech_power",            # xfarm 3.0: added by gate_terms
    "contact_force_moving": "ground_reaction_force_moving",
    "wheel_air_time": "wheel_air_dwell",
    "touchdown_count": "wheel_contact_cycles",
    "soft_landing": "soft_landing",
    "hip_deviation": "joint_deviation_hip",
    "joint_position": "joint_pos_penalty",
    "stand_still": "stand_still",
    "motion_without_command": "no_command_motion",
    "off_direction_motion": "off_direction",
    "joint_limits": "joint_limits",        # xfarm 3.0: added by gate_terms
    "self_collision": "self_collision",    # xfarm 3.0: added by gate_terms
}

TERMINATION_TILT_DEG = 70.0


def s6_speed_fixes(exp: dict | None = None) -> dict[str, Any] | None:
    """Return resolved S6 speed-fix settings when enabled (env flag or config), else None.

    Default is OFF so baseline S6 / v1.2.1 behavior is untouched unless opted in via
    ``XFARM_S6_SPEED_FIXES=1`` / ``DARK_S6_FIXES=1`` or ``s6_speed_fixes: true`` in config.yaml.
    """
    raw = (exp or {}).get("s6_speed_fixes")
    if raw is False:
        return None
    env_on = os.environ.get("XFARM_S6_SPEED_FIXES", "0") == "1" or os.environ.get("DARK_S6_FIXES", "0") == "1"
    if not raw and not env_on:
        return None
    over = raw if isinstance(raw, dict) else {}
    return {
        "x_max": float(over.get("x_max", 8.0)),
        "x_lin_scale": float(over.get("x_lin_scale", 8.0)),
        "max_progress_rate": float(over.get("max_progress_rate", 8.5)),
        "cap_to_command": bool(over.get("cap_to_command", True)),
        "cap_margin": float(over.get("cap_margin", 0.0)),
        "track_k": float(over.get("track_k", 0.15)),
        "track_std_max": float(over.get("track_std_max", 2.24)),
        "legs_only_headroom": bool(over.get("legs_only_headroom", True)),
        "normalize_mech_power": bool(over.get("normalize_mech_power", True)),
    }


def capped_directional_progress(
    env,
    inner=None,
    command_name: str = "twist",
    command_threshold: float = 0.1,
    max_progress_rate: float = 8.5,
    cap_to_command: bool = True,
    cap_margin: float = 0.0,
    **inner_params,
):
    """Wrap starter-kit ``directional_progress`` to enforce ``cap_to_command`` even when the
    underlying function (e.g. read-only ``dark``) lacks a ``cap_to_command`` parameter."""
    import torch

    sig = inspect.signature(inner).parameters if callable(inner) else {}
    call_kw: dict[str, Any] = {
        "command_name": command_name,
        "command_threshold": command_threshold,
        "max_progress_rate": max_progress_rate,
        **{k: v for k, v in inner_params.items() if not sig or k in sig},
    }
    if "cap_to_command" in sig:
        call_kw["cap_to_command"] = cap_to_command
        if "cap_margin" in sig:
            call_kw["cap_margin"] = cap_margin
        return inner(env, **call_kw)
    rate = inner(env, **call_kw)
    if cap_to_command:
        cmd_xy = env.command_manager.get_command(command_name)[:, :2]
        cap = torch.norm(cmd_xy, dim=1) + (cap_margin if cap_margin != 0.0 else 0.0)
        rate = torch.minimum(rate, cap.clamp(min=0.0))
    return rate


def section6() -> dict[str, tuple[str, float, str]]:
    """name -> (group, weight, formula) from envsuite (fallback: weights only, from TASK_NAMES)."""
    try:
        from envsuite.rewards import REWARD_TERMS
        return dict(REWARD_TERMS)
    except Exception:  # noqa: BLE001 - envsuite < 1.2
        return {}


def task_name(name: str) -> str | None:
    return TASK_NAMES.get(name, name)


def apply_rewards(rewards: dict, exp: dict) -> list[str]:
    """Apply the preset then ``exp['rewards']`` to the task's reward dict (in place)."""
    warn: list[str] = []
    preset = (exp.get("reward_preset") or "section6").lower()
    if preset == "section6":
        table = section6()
        if not table:
            warn.append("reward_preset section6: envsuite.rewards unavailable (envsuite < 1.2); task weights kept")
        for name, (_g, w, _f) in table.items():
            tn = TASK_NAMES.get(name)
            if tn is None or tn not in rewards:
                if w:
                    warn.append(f"reward_preset section6: '{name}' (w={w}) has no task term"
                                + (f" '{tn}'" if tn else "") + "; add it in policy.py")
                continue
            rewards[tn].weight = float(w)
    elif preset != "task":
        warn.append(f"reward_preset: unknown '{preset}' (section6 | task); task weights kept")
    for name, spec in (exp.get("rewards") or {}).items():
        tn = task_name(name)
        term = rewards.get(tn) if tn else None
        if term is None:
            warn.append(f"rewards.{name}: no such reward term (add it in policy.py)")
            continue
        if isinstance(spec, dict):
            if spec.get("weight") is not None:
                term.weight = float(spec["weight"])
            if spec.get("params"):
                term.params = {**(term.params or {}), **spec["params"]}
        else:
            term.weight = float(spec)

    s6 = s6_speed_fixes(exp)
    if s6 is not None:
        prog = rewards.get("directional_progress")
        if prog is not None:
            p_params = dict(prog.params or {})
            if prog.func is not capped_directional_progress:
                p_params["inner"] = prog.func
                prog.func = capped_directional_progress
            p_params["max_progress_rate"] = s6["max_progress_rate"]
            p_params["cap_to_command"] = s6["cap_to_command"]
            if s6["cap_margin"] != 0.0:
                p_params["cap_margin"] = s6["cap_margin"]
            prog.params = p_params
        for tn in ("track_lin_vel_x", "track_avg_lin_vel_xy"):
            t = rewards.get(tn)
            if t is not None:
                t.params = {**(t.params or {}), "k": s6["track_k"], "std_max": s6["track_std_max"]}
        t_lin = rewards.get("track_lin_vel_x_lin")
        if t_lin is not None and "scale" in (t_lin.params or {}):
            t_lin.params = {**(t_lin.params or {}), "scale": s6["x_lin_scale"]}
    return warn


def apply_tilt_termination(terminations: dict, exp: dict) -> list[str]:
    """Fall = tilt >= ``termination.tilt_deg`` (default 70 deg), as in the suite."""
    import math
    t = (exp.get("termination") or {})
    deg = t.get("tilt_deg", TERMINATION_TILT_DEG)
    if deg is None:
        return []
    term = terminations.get("fell_over")
    if term is not None:
        term.params = {**(term.params or {}), "limit_angle": math.radians(float(deg))}
        return []
    try:
        from mjlab.envs import mdp
        from mjlab.managers.termination_manager import TerminationTermCfg
    except Exception as e:  # noqa: BLE001
        return [f"termination.tilt_deg: cannot add the tilt termination ({e})"]
    terminations["fell_over"] = TerminationTermCfg(func=mdp.bad_orientation,
                                                   params={"limit_angle": math.radians(float(deg))})
    return []


def mapping_markdown() -> str:
    tab = section6()
    rows = ["| Section 6 term | Group | Weight | Starter-task term |", "|---|---|---|---|"]
    for name, tn in TASK_NAMES.items():
        g, w = (tab.get(name) or ("?", "?", ""))[:2]
        rows.append(f"| `{name}` | {g} | {w} | {f'`{tn}`' if tn else '_none: add in policy.py_'} |")
    return "\n".join(rows) + "\n"


def describe(env_rewards: dict) -> dict[str, Any]:
    return {k: getattr(v, "weight", None) for k, v in env_rewards.items()}

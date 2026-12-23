"""Sobol-scramble randomization, Wilson gates, Fisher sensitivity, budget packer (Task 9)."""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np

import hil_factors as HF
from factor_registry import PRODUCT_FLOOR, REGISTRY, WHEEL_GROUP
from scoring import fisher_sensitivity, wilson_interval

WILSON_GATE_N = 16
AUX_TAG = 0xC9          # Cranley–Patterson / scramble aux stream [S, 0xC9]
CASE_PERM_TAG = 0xC0FFEE
CMD_SCALE_LO = 0.6
CMD_SCALE_HI = 1.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    return wilson_interval(k, n, z=z)


def wilson_gates(n: int, pass_random: float = 0.8) -> bool:
    """Random PASS gate is allowed only when N ≥ 16 (pass_random kept for API symmetry)."""
    _ = pass_random
    return int(n) >= WILSON_GATE_N


def _fmt_tok(name: str, val: Any) -> str:
    if isinstance(val, bool):
        return f"{name}={'true' if val else 'false'}"
    if isinstance(val, (tuple, list)):
        return f"{name}={'/'.join(str(float(x)) for x in val)}"
    if isinstance(val, float):
        return f"{name}={val:.6g}"
    return f"{name}={val}"


def _eligible_names(
    *,
    world: str | None,
    without: Iterable[str] | None,
    pinned: Iterable[str] | None,
    case_spec: dict | None,
) -> list[str]:
    skip = {t.strip().split("=", 1)[0] for t in (without or ())}
    skip |= {t.strip().split("=", 1)[0] for t in (pinned or ())}
    if case_spec:
        skip |= set(case_spec.keys())
        if any(k.startswith("payload") for k in case_spec):
            skip.add("payload")
        if "push" in case_spec or "pushes" in case_spec:
            skip.add("push")
    names: list[str] = []
    for name, row in REGISTRY.items():
        if name in skip or name in WHEEL_GROUP:
            continue
        if row.rand is None and not row.choices:
            continue
        # World filter via FACTORS.yaml targets when available
        f = HF.FACTORS.get(name)
        if world and f is not None:
            tgt = f.target(world if world != "official" else "official")
            if tgt is None and name not in ("motor_strength_global", "supply_voltage", "kp_scale"):
                # still allow Part-B physical rows even when yaml target is missing
                if row.rand is None and not row.choices:
                    continue
        names.append(name)
    # Wheel as a coupled group (unless excluded)
    if "wheel_max_speed" not in skip and "wheel_speed_mode" not in skip:
        names.extend(["wheel_max_speed", "wheel_speed_mode"])
    return names


def draws(
    n: int,
    master_seed: int,
    cases: list[str],
    with_: list[str] | None = None,
    *,
    world_of: Callable[[str], str | None] | None = None,
    without: Iterable[str] | None = None,
    rand_cmd: bool = False,
    case_spec_of: Callable[[str], dict | None] | None = None,
    rand_without: Iterable[str] | None = None,
) -> list[dict[str, Any]]:
    """Return **n valid** episode draws (Sobol scramble).

    Each dict: i, case, seed, with, cmd_scale, time_scale, qmc, qmc_index.
    Seeds from default_rng([S, i]); aux stream [S, 0xC9]. Raw QMC index h advances
    on rejects; only successes consume i.
    """
    if n < 0:
        raise HF.FactorError("n must be >= 0")
    if not cases:
        raise HF.FactorError("draws needs at least one case id")

    S = int(master_seed)
    aux = np.random.default_rng([S, AUX_TAG])
    rng_cases = np.random.default_rng([S, CASE_PERM_TAG])
    order = list(cases)
    rng_cases.shuffle(order)

    user_with = list(with_ or [])
    user_pins = {t.split("=", 1)[0].strip() for t in user_with}
    excl = list(without or []) + list(rand_without or ())

    # Dimension = max over worlds (stable upper bound)
    all_elig = _eligible_names(world=None, without=excl, pinned=user_pins, case_spec=None)
    d = max(1, len([x for x in all_elig if x not in WHEEL_GROUP]) + (
        2 if "wheel_max_speed" in all_elig else 0
    ))
    eng = HF.make_sobol(d, S)

    out: list[dict[str, Any]] = []
    h = 0
    i = 1
    max_attempts = max(1000, n * 50)
    attempts = 0
    rejects = 0
    last_err = ""
    case_i = 0

    while len(out) < n and attempts < max_attempts:
        attempts += 1
        case = order[case_i % len(order)]
        case_i += 1
        world = None
        if world_of is not None:
            world = world_of(case)
            if callable(world):
                world = world()
        world = world or "drive"
        spec = case_spec_of(case) if case_spec_of else None
        elig = _eligible_names(world=world, without=excl, pinned=user_pins, case_spec=spec)
        ordered = [x for x in elig if x not in WHEEL_GROUP]
        if "wheel_max_speed" in elig:
            ordered_dims = ordered + ["wheel_max_speed", "wheel_speed_mode"]
        else:
            ordered_dims = ordered

        try:
            u = HF.sobol_unit(eng, h, d)
            drawn = HF.sample_factors_sobol(ordered_dims, u, aux_rng=aux)
            # Validate product / ranges via Part B
            values = dict(drawn)
            HF.apply_wheel_coupling(values, set(), set(x.split("=", 1)[0] for x in excl))
            HF.validate_resolved(values, context=f"draw:h={h}")

            # User pins win (P0-02): omit drawn keys that user pinned
            toks = [_fmt_tok(k, v) for k, v in sorted(drawn.items()) if k not in user_pins]
            # Then append user_with so resolve(user + draw) or draw-then-user both work
            toks_final = toks  # caller merges user_with after draws

            cmd_scale = 1.0
            time_scale = 1.0
            if rand_cmd:
                cmd_scale = float(aux.uniform(CMD_SCALE_LO, CMD_SCALE_HI))
                time_scale = 1.0 / cmd_scale

            ep_rng = np.random.default_rng([S, i])
            seed = int(ep_rng.integers(0, 2**31 - 1))

            out.append({
                "i": i,
                "case": case,
                "seed": seed,
                "with": toks_final,
                "cmd_scale": cmd_scale,
                "time_scale": time_scale,
                "qmc": "sobol_scramble",
                "qmc_index": h,
                "world": world,
            })
            i += 1
        except HF.FactorError as e:
            rejects += 1
            last_err = str(e)
        h += 1

    if len(out) < n:
        raise HF.FactorError(
            f"could only obtain {len(out)}/{n} valid draws "
            f"(attempts={attempts}, rejects={rejects}, last={last_err!r})"
        )
    return out


def sensitivity(
    rows: list[dict],
    *,
    min_n: int = 100,
    min_per_half: int = 20,
    alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Fisher + Holm observational sensitivity; `flag` only when powered (N≥100, halves≥20)."""
    n = len(rows)
    # Collect numeric factor names from draw/factors
    names: set[str] = set()
    for r in rows:
        d = r.get("draw") or r.get("factors") or {}
        if isinstance(d, dict):
            names.update(k for k, v in d.items() if isinstance(v, (int, float)))

    if n < min_n:
        # Still return per-factor rows with flag=False (rates-only / underpowered)
        out = []
        for name in sorted(names):
            out.append({
                "factor": name,
                "flag": False,
                "n": n,
                "note": f"N={n} < {min_n}: rates only, no flag",
            })
        if not out:
            out.append({"factor": None, "flag": False, "n": n,
                        "note": f"N={n} < {min_n}: rates only, no flag"})
        return out

    raw = fisher_sensitivity(rows, min_n=min_n, min_half=min_per_half, alpha=alpha)
    # fisher_sensitivity returns [{"n", "flagged", "factors": [...]}] when powered
    if raw and "factors" in raw[0]:
        return list(raw[0]["factors"])
    # Fallback: underpowered note from scoring helper
    return [{"factor": None, "flag": False, "n": n, "note": raw[0].get("note", "")}]


def pack_budget(
    case_ids: list[str],
    cases: dict,
    *,
    budget_min: float,
    master_seed: int = 0,
    factor: float = 1.6,
    margin: float = 0.10,
) -> list[str]:
    """Seeded shuffle + greedy pack by wall seconds until budget_min minutes (−margin)."""
    S = int(master_seed)
    rng = np.random.default_rng([S, AUX_TAG])
    ids = list(case_ids)
    rng.shuffle(ids)

    budget_s = float(budget_min) * 60.0 * (1.0 - float(margin))
    used = 0.0
    picked: list[str] = []
    for cid in ids:
        c = cases.get(cid)
        spec = getattr(c, "spec", None) if c is not None else None
        if isinstance(c, dict):
            spec = c.get("spec") or spec
        secs = 12.0
        if isinstance(spec, dict):
            secs = float(spec.get("secs") or spec.get("duration_s") or 12.0)
        wall = float(factor) * secs
        if picked and used + wall > budget_s:
            continue
        if not picked and wall > budget_s:
            # Always take at least one case
            picked.append(cid)
            break
        picked.append(cid)
        used += wall
        if used >= budget_s:
            break
    return picked


def apply_cmd_scale(spec: dict, cmd_scale: float, time_scale: float) -> dict:
    """Multiply cmd speeds by s; divide secs / t100 / deadline by s (= × time_scale)."""
    out = dict(spec)
    s = float(cmd_scale)
    ts = float(time_scale)
    for k in ("vx", "vy", "wz", "cmd_vx", "cmd_vy", "cmd_wz", "speed", "vmax"):
        if k in out and isinstance(out[k], (int, float)):
            out[k] = float(out[k]) * s
    for k in ("secs", "duration_s", "t100", "deadline", "deadline_s", "t_deadline"):
        if k in out and isinstance(out[k], (int, float)):
            out[k] = float(out[k]) * ts
    # Segment lists: [(secs, vx, vy, wz), ...]
    if "segs" in out and isinstance(out["segs"], (list, tuple)):
        segs = []
        for seg in out["segs"]:
            if isinstance(seg, (list, tuple)) and len(seg) >= 1:
                seg = list(seg)
                seg[0] = float(seg[0]) * ts
                for j in range(1, min(4, len(seg))):
                    if isinstance(seg[j], (int, float)):
                        seg[j] = float(seg[j]) * s
                segs.append(type(out["segs"])(seg) if not isinstance(out["segs"], list) else seg)
            else:
                segs.append(seg)
        out["segs"] = segs
    return out


__all__ = [
    "wilson",
    "wilson_gates",
    "draws",
    "sensitivity",
    "pack_budget",
    "apply_cmd_scale",
    "WILSON_GATE_N",
    "PRODUCT_FLOOR",
]

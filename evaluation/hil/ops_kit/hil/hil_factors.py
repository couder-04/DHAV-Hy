"""HIL factor registry (factors.yaml) + Part B resolve / validate / Halton.

Task 4 CLI path: HilFactor / FactorSet / resolve(world, profile, realism, ...).
Part B path (keyword-only): resolve_part_b / ResolvedFactors / Halton wheel group.
`resolve()` dispatches: positional world str → CLI; kwargs-only → Part B.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable

import yaml

from factor_registry import (
    ALLOWED_OVERLAY_KEYS,
    CASE_OWNED_KEYS,
    CASE_OWNED_PHYSICS_CATALOGS,
    DEFAULT_MOTOR,
    DEFAULT_VOLTAGE,
    DIM_WHEEL_MODE,
    DIM_WHEEL_W,
    HALTON_CONVENTION,
    PRODUCT_FLOOR,
    REGISTRY,
    WHEEL_GROUP,
    WHEEL_MODES,
    FactorRow,
)

HERE = Path(__file__).resolve().parent
_YAML = HERE / "factors.yaml"

# Free-spin wheel balance: tau_stall*(1 - w/v_nl) = coulomb0 + friction + b_w*w
_TAU_STALL = 14.0
_COULOMB0 = 0.2
_V_NL_DAMP = 45.0
_B_W_VNL = 0.03388889


class FactorError(ValueError):
    pass


# --------------------------------------------------------------------------------------------- Task 4 registry
@dataclass(frozen=True)
class HilFactor:
    name: str
    group: str
    latency: str | None
    drive: str | None
    envsuite: str | None
    unit: str
    add: object = None
    remove: object = None
    rand: object = None
    official: str | None = None
    coupled: tuple = ()
    aliases: tuple = ()
    requires: tuple = ()
    src: str = ""
    why: str = ""

    def target(self, world: str) -> tuple[str, str, float] | None:
        raw = {"drive": self.drive, "envsuite": self.envsuite, "official": self.official}.get(world)
        if raw is None:
            return None
        raw = str(raw)
        if raw.startswith("fixed:"):
            return ("fixed", "", 1.0)
        if ":" not in raw:
            return None
        kind, rest = raw.split(":", 1)
        k = 1.0
        if "*" in rest:
            tgt, maybe = rest.rsplit("*", 1)
            try:
                k = float(maybe)
                rest = tgt
            except ValueError:
                pass
        return (kind, rest, k)


@dataclass
class FactorSet:
    world: str
    profile: str
    realism: str
    values: dict[str, object]
    removed: list[str]
    notes: list[str]

    def digest(self) -> str:
        blob = json.dumps(self.values, sort_keys=True, default=_json_default)
        return hashlib.sha1(blob.encode()).hexdigest()[:10]

    def as_json(self) -> dict:
        return {
            "world": self.world,
            "profile": self.profile,
            "realism": self.realism,
            "values": self.values,
            "removed": list(self.removed),
            "notes": list(self.notes),
            "digest": self.digest(),
        }


def _json_default(o):
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def _as_tuple(v):
    if v is None:
        return ()
    if isinstance(v, (list, tuple)):
        return tuple(v)
    return (v,)


def load(path: Path | None = None) -> dict[str, HilFactor]:
    data = yaml.safe_load((path or _YAML).read_text())
    out: dict[str, HilFactor] = {}
    for row in data:
        if not isinstance(row, dict) or "name" not in row:
            continue
        f = HilFactor(
            name=row["name"],
            group=str(row.get("group", "")),
            latency=row.get("latency"),
            drive=row.get("drive"),
            envsuite=row.get("envsuite"),
            unit=str(row.get("unit", "")),
            add=row.get("add"),
            remove=row.get("remove"),
            rand=row.get("rand"),
            official=row.get("official"),
            coupled=_as_tuple(row.get("coupled")),
            aliases=_as_tuple(row.get("aliases")),
            requires=_as_tuple(row.get("requires")),
            src=str(row.get("src", "")),
            why=str(row.get("why", "")),
        )
        out[f.name] = f
    return out


FACTORS: dict[str, HilFactor] = load()


def alias_table() -> dict[str, tuple[str, float]]:
    """alias -> (row name, k). A value under the alias is multiplied by k to get row units."""
    out: dict[str, tuple[str, float]] = {}
    for f in FACTORS.values():
        for a in f.aliases:
            name, k = a, 1.0
            if "*" in a:
                name, ks = a.rsplit("*", 1)
                try:
                    k = float(ks)
                except ValueError:
                    name, k = a, 1.0
            out[name] = (f.name, k)
    return out


def _parse_target_k(spec: str | None) -> float:
    if not spec or "*" not in str(spec):
        return 1.0
    _, maybe = str(spec).rsplit("*", 1)
    try:
        return float(maybe)
    except ValueError:
        return 1.0


def _row_k(f: HilFactor, world: str) -> float:
    t = f.target(world)
    return t[2] if t else 1.0


def _s2r_far_nominal(key: str):
    import s2r
    neut = s2r.RANGES["neutral"][key]
    nom = s2r.RANGES["nominal"][key]
    # ranges are often [lo, hi] or a scalar
    if isinstance(nom, (list, tuple)) and len(nom) == 2:
        lo, hi = float(nom[0]), float(nom[1])
        n0 = float(neut[0]) if isinstance(neut, (list, tuple)) else float(neut)
        # far end from neutral
        return hi if abs(hi - n0) >= abs(lo - n0) else lo
    if isinstance(nom, (list, tuple)):
        return float(nom[-1])
    return float(nom)


def _s2r_neutral(key: str):
    import s2r
    neut = s2r.RANGES["neutral"][key]
    if isinstance(neut, (list, tuple)):
        return float(neut[0])
    return float(neut)


def _es_factor(name: str):
    from envsuite import factors as ESF
    for f in ESF.FACTORS:
        if f.name == name:
            return f
    return None


def add_value(f: HilFactor, world: str):
    if f.add is not None:
        return _coerce_loaded(f, f.add)
    t = f.target(world)
    if t is None:
        raise FactorError(f"{f.name} has no add default for {world}")
    kind, tgt, k = t
    if kind == "flag":
        import realism
        v = realism.PRESETS["eval"][tgt]
        return float(v) / k if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    if kind == "s2r":
        return float(_s2r_far_nominal(tgt)) / k
    if kind == "es":
        ef = _es_factor(tgt)
        if ef is None:
            raise FactorError(f"{f.name}: unknown envsuite factor {tgt}")
        return float(ef.levels[1]) / k
    if kind in ("rz", "event", "pi", "world"):
        raise FactorError(f"{f.name} must declare add= explicitly ({kind})")
    raise FactorError(f"{f.name} has no add default")


def remove_value(f: HilFactor, world: str):
    if f.remove is not None or ("remove" in f.__dataclass_fields__ and f.remove is not None):
        # YAML null → None means intentional "clear"; distinguish missing vs null via raw?
        pass
    # HilFactor.remove can be None meaning "clear / none" for events, or missing default
    if f.name in ("payload", "push") and f.remove is None:
        return None
    if f.remove is not None:
        return _coerce_loaded(f, f.remove)
    # surface remove: none
    if f.name == "surface":
        return "none"
    t = f.target(world)
    if t is None:
        raise FactorError(f"{f.name} has no remove default for {world}")
    kind, tgt, k = t
    if kind == "flag":
        import realism
        v = realism.PRESETS["off"][tgt]
        return float(v) / k if isinstance(v, (int, float)) and not isinstance(v, bool) else v
    if kind == "s2r":
        return float(_s2r_neutral(tgt)) / k
    if kind == "es":
        ef = _es_factor(tgt)
        if ef is None:
            raise FactorError(f"{f.name}: unknown envsuite factor {tgt}")
        return float(ef.nominal) / k if not isinstance(ef.nominal, bool) else ef.nominal
    if kind in ("rz", "event"):
        raise FactorError(f"{f.name} must declare remove= explicitly ({kind})")
    if kind == "pi":
        return "off"
    raise FactorError(f"{f.name} has no remove default")


def _coerce_loaded(f: HilFactor, v):
    """Normalize YAML-loaded add/remove into row units."""
    if f.unit == "bool":
        return bool(v)
    if isinstance(v, list):
        return [float(x) for x in v]
    if isinstance(v, str) and f.unit.startswith("auto|"):
        return v
    if isinstance(v, str) and v in ("damp", "v_nl", "none", "hw", "auto", "off", "on"):
        return v
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return float(v)
    return v


def parse_items(items: list[str]) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for it in items:
        for part in str(it).split(","):
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                n, v = part.split("=", 1)
                out.append((n.strip(), v.strip()))
            else:
                out.append((part, None))
    return out


def _parse_row_value(f: HilFactor, raw: str | None, world: str):
    if raw is None:
        return add_value(f, world)
    if f.unit == "bool":
        if raw.lower() in ("1", "true", "on", "yes"):
            return True
        if raw.lower() in ("0", "false", "off", "no"):
            return False
        raise FactorError(f"{f.name} expects bool, got {raw!r}")
    if "/" in raw and (f.name in ("payload", "push", "wind") or " / " in f.unit or f.unit.startswith("kg")):
        parts = [float(x) for x in raw.split("/")]
        return parts
    if raw in ("on", "off", "auto", "hw", "damp", "v_nl", "none") or "|" in f.unit:
        # choice-like strings
        if f.name == "load_sim" and raw not in ("auto", "hw", "off"):
            raise FactorError(f"load_sim must be auto|hw|off, got {raw!r}")
        if f.name == "wheel_speed_mode" and raw not in ("damp", "v_nl"):
            raise FactorError(f"wheel_speed_mode must be damp|v_nl, got {raw!r}")
        if f.name == "surface" or raw in ("none", "marble", "wet_marble", "grass", "damp_grass", "organiser") or raw.startswith("mu:"):
            return raw
        if raw in ("on", "off", "auto", "hw", "damp", "v_nl"):
            return raw
    try:
        return float(raw)
    except ValueError:
        return raw


def _expand_without(tokens: list[str]) -> list[str]:
    names: list[str] = []
    groups = {f.group for f in FACTORS.values()}
    for tok in tokens:
        if tok == "all":
            names.extend(FACTORS)
        elif tok == "model":
            names.extend(n for n, f in FACTORS.items() if f.latency == "MODEL")
        elif tok in groups:
            names.extend(n for n, f in FACTORS.items() if f.group == tok)
        else:
            names.append(tok)
    # unique, stable
    seen, out = set(), []
    for n in names:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _map_alias(name: str, raw: str | None, world: str, aliases: dict[str, tuple[str, float]]):
    """Return (row_name, value_in_row_units)."""
    if name in FACTORS:
        return name, _parse_row_value(FACTORS[name], raw, world)
    if name in aliases:
        row, k = aliases[name]
        f = FACTORS[row]
        if raw is None:
            return row, add_value(f, world)
        # alias value is in alias units; multiply by k → row units
        if f.unit == "bool":
            return row, _parse_row_value(f, raw, world)
        try:
            return row, float(raw) * k
        except (TypeError, ValueError):
            return row, _parse_row_value(f, raw, world)
    raise FactorError(f"unknown factor {name!r}")


def _is_fixed(f: HilFactor, world: str) -> bool:
    t = f.target(world)
    return bool(t and t[0] == "fixed")


def _world_spec(f: HilFactor, world: str) -> str | None:
    return {"drive": f.drive, "envsuite": f.envsuite, "official": f.official}.get(world)


def _req_on(req: str, values: dict, realism_name: str, world: str) -> bool:
    if req in values:
        v = values[req]
        return bool(v) if not isinstance(v, (int, float)) or isinstance(v, bool) else abs(float(v)) > 0
    # realism preset flag dest
    import realism
    preset = realism.PRESETS.get(realism_name, realism.PRESETS["off"])
    f = FACTORS.get(req)
    if f is None:
        return False
    t = f.target(world)
    if t and t[0] == "flag" and t[1] in preset:
        return bool(preset[t[1]])
    return False


def resolve_world(world: str, profile: str, realism: str = "off",
                  with_=(), without=()) -> FactorSet:
    """CLI resolve: case overlays are applied by the caller; this only handles --with/--without."""
    if world not in ("drive", "envsuite", "official"):
        raise FactorError(f"unknown world {world!r}")
    aliases = alias_table()
    notes: list[str] = []
    removed: list[str] = []
    values: dict[str, object] = {}
    pinned_rows: dict[str, object] = {}  # last --with wins

    with_items = parse_items(list(with_ or ()))

    without_names: list[str] = []
    explicit_without: set[str] = set()
    groups = {f.group for f in FACTORS.values()}
    for tok in without or ():
        expanded = _expand_without([tok])
        without_names.extend(expanded)
        if tok not in ("all", "model") and tok not in groups:
            # exact factor / alias name
            row = tok
            if tok not in FACTORS and tok in aliases:
                row = aliases[tok][0]
            explicit_without.add(row)

    for name in without_names:
        row = name
        if name not in FACTORS and name in aliases:
            row = aliases[name][0]
        if row not in FACTORS:
            raise FactorError(f"unknown factor {name!r}")
        f = FACTORS[row]
        if _is_fixed(f, world):
            if row in explicit_without:
                raise FactorError(f"{row} is measured on the Pi / structural: {f.why}")
            notes.append(f"{row} is fixed (MODEL/REAL); skipped under group removal")
            continue
        spec = _world_spec(f, world)
        if spec is None:
            notes.append(f"{row} not modelled in {world}: {f.why}")
            removed.append(row)
            continue
        try:
            values[row] = remove_value(f, world)
            removed.append(row)
        except FactorError as e:
            notes.append(str(e))
            removed.append(row)

    # --with (later wins)
    alias_hits: dict[str, object] = {}
    for name, raw in with_items:
        row, val = _map_alias(name, raw, world, aliases)
        f = FACTORS[row]
        spec = _world_spec(f, world)
        if spec is None:
            # point at the other row when why mentions it
            raise FactorError(f"{row} is not modelled in the {world} world: {f.why}")
        if row == "sim_act_delay" or name in ("sim_act_delay", "act_delay_ms"):
            raise FactorError(f"{row} would double-count the action delay: {f.why}")
        t = f.target(world)
        if t and t[0] == "s2r" and profile in ("off", None, ""):
            raise FactorError(f"{row} needs an s2r profile; use --profile neutral (not off)")
        if name in aliases and row in alias_hits and alias_hits[row] != val:
            raise FactorError(f"conflicting aliases for {row}: {alias_hits[row]!r} vs {val!r}")
        if name in aliases:
            alias_hits[row] = val
        pinned_rows[row] = val

    values.update(pinned_rows)

    # requires: drop + note
    for row in list(values):
        f = FACTORS[row]
        if not f.requires:
            continue
        if row in removed and row not in pinned_rows:
            continue
        missing = [r for r in f.requires if not _req_on(r, values, realism, world)]
        if missing and row in pinned_rows:
            notes.append(f"{row} needs {missing[0]}; not applied")
            values.pop(row, None)

    # wheel coupling: W without mode → damp
    if "wheel_max_speed" in values and "wheel_speed_mode" not in values:
        values["wheel_speed_mode"] = "damp"
    if "wheel_speed_mode" in values and "wheel_max_speed" not in values:
        raise FactorError("wheel_speed_mode without wheel_max_speed: no target W")

    return FactorSet(world=world, profile=str(profile), realism=str(realism),
                     values=values, removed=removed, notes=notes)


def plan_for(fs: FactorSet) -> dict[str, dict]:
    plan = {"flag": {}, "s2r": {}, "rz": {}, "es": {}, "event": {}, "pi": {}}
    for name, val in fs.values.items():
        if name.startswith("_"):
            continue
        f = FACTORS.get(name)
        if f is None:
            continue
        t = f.target(fs.world)
        if t is None:
            continue
        kind, tgt, k = t
        if kind == "fixed":
            continue
        out_v = val
        if isinstance(val, (int, float)) and not isinstance(val, bool) and k != 1.0:
            out_v = float(val) * k
        if kind == "event":
            plan["event"][tgt] = list(val) if isinstance(val, (list, tuple)) else val
        elif kind == "flag":
            plan["flag"][tgt] = out_v
        elif kind == "s2r":
            plan["s2r"][tgt] = out_v
        elif kind == "rz":
            plan["rz"][tgt] = out_v if not isinstance(out_v, list) else out_v
        elif kind == "es":
            plan["es"][tgt] = out_v
        elif kind == "pi":
            plan["pi"][tgt] = out_v
        elif kind == "world":
            # official world keys (comma-separated targets get the same value)
            for key in tgt.split(","):
                plan.setdefault("world", {})[key.strip()] = out_v
    return plan


def resolve_wheel_after_factors(fs: FactorSet) -> FactorSet:
    """Re-solve b_w / v_nl so free-spin == W given wheel_friction (lock #14)."""
    if "wheel_max_speed" not in fs.values:
        return fs
    W = float(fs.values["wheel_max_speed"])
    mode = str(fs.values.get("wheel_speed_mode", "damp"))
    fric = float(fs.values.get("wheel_friction", 0.0) or 0.0)
    # supply_voltage has no drive target today — ignored until it does
    vals = dict(fs.values)
    if mode == "damp":
        v_nl = _V_NL_DAMP
        b_w = max(0.005, (_TAU_STALL * (1.0 - W / v_nl) - _COULOMB0 - fric) / W)
    elif mode == "v_nl":
        b_w = _B_W_VNL
        denom = _TAU_STALL - _COULOMB0 - fric - b_w * W
        v_nl = _TAU_STALL * W / max(denom, 0.05)
    else:
        raise FactorError(f"unknown wheel_speed_mode {mode!r}")
    vals["_wheel_v_nl"] = float(v_nl)
    vals["_wheel_b_w"] = float(b_w)
    vals["_wheel_fric"] = float(fric)
    # also expose as s2r-facing keys used by wheel_params / job_build
    vals["wheel_v_nl"] = float(v_nl)
    vals["wheel_b_w"] = float(b_w)
    return FactorSet(world=fs.world, profile=fs.profile, realism=fs.realism,
                     values=vals, removed=list(fs.removed), notes=list(fs.notes))


def free_spin_rad_s(fs: FactorSet) -> float:
    """Modelled free-spin ω from stall / v_nl / b_w / friction (MODEL)."""
    v_nl = float(fs.values.get("_wheel_v_nl") or fs.values.get("wheel_v_nl") or _V_NL_DAMP)
    b_w = float(fs.values.get("_wheel_b_w") or fs.values.get("wheel_b_w") or _B_W_VNL)
    fric = float(fs.values.get("_wheel_fric", fs.values.get("wheel_friction", 0.0)) or 0.0)
    return (_TAU_STALL - _COULOMB0 - fric) / (_TAU_STALL / v_nl + b_w)


def resolve(*args, **kwargs):
    """Dispatch: resolve("drive", "organiser", "off", with_=...) or resolve(with_=..., profile={...})."""
    if args and isinstance(args[0], str):
        world = args[0]
        profile = args[1] if len(args) > 1 else kwargs.pop("profile", "off")
        realism = args[2] if len(args) > 2 else kwargs.pop("realism", "off")
        with_ = kwargs.pop("with_", ())
        without = kwargs.pop("without", ())
        if kwargs:
            raise TypeError(f"unexpected kwargs for CLI resolve: {sorted(kwargs)}")
        return resolve_world(world, profile, realism, with_=with_, without=without)
    return resolve_part_b(**kwargs)


# --------------------------------------------------------------------------------------------- Part B
@dataclass
class ResolvedFactors:
    values: dict[str, Any]
    pinned: set[str] = field(default_factory=set)
    excluded: set[str] = field(default_factory=set)
    notes: list[str] = field(default_factory=list)
    profile: dict[str, Any] = field(default_factory=dict)
    draw: dict[str, Any] | None = None

    def motor(self) -> float:
        return float(self.values.get("motor_strength_global", DEFAULT_MOTOR))

    def voltage(self) -> float:
        return float(self.values.get("supply_voltage", DEFAULT_VOLTAGE))

    def product(self) -> float:
        return self.motor() * self.voltage()


def parse_with_token(tok: str) -> tuple[str, Any]:
    """Parse NAME or NAME=V (payload=K/X/Y/Z, push=N/S)."""
    if "=" not in tok:
        name = tok.strip()
        if name not in REGISTRY:
            raise FactorError(f"unknown factor {name!r}")
        row = REGISTRY[name]
        if row.add is None:
            raise FactorError(f"{name} has no bare add value; use {name}=VALUE")
        return name, row.add
    name, raw = tok.split("=", 1)
    name = name.strip()
    if name not in REGISTRY:
        raise FactorError(f"unknown factor {name!r}")
    row = REGISTRY[name]
    return name, _coerce_part_b(row, raw.strip())


def _coerce_part_b(row: FactorRow, raw: str) -> Any:
    if row.choices is not None:
        if raw not in row.choices:
            raise FactorError(f"{row.name} must be one of {row.choices}, got {raw!r}")
        return raw
    if row.name == "payload":
        parts = [float(x) for x in raw.split("/")]
        if len(parts) != 4:
            raise FactorError("payload expects kg/x_cm/y_cm/z_cm")
        return tuple(parts)
    if row.name == "push":
        parts = [float(x) for x in raw.split("/")]
        if len(parts) != 2:
            raise FactorError("push expects N/s")
        return tuple(parts)
    if raw in ("true", "True", "on"):
        return True
    if raw in ("false", "False", "off"):
        return False
    return float(raw)


def apply_wheel_coupling(
    values: dict[str, Any],
    pinned: set[str],
    excluded: set[str],
) -> None:
    """Mutate values/pinned/excluded for the coupled wheel group."""
    w_set = "wheel_max_speed" in values and "wheel_max_speed" not in excluded
    m_set = "wheel_speed_mode" in values and "wheel_speed_mode" not in excluded
    w_ex = "wheel_max_speed" in excluded
    m_ex = "wheel_speed_mode" in excluded

    if w_ex:
        excluded.add("wheel_speed_mode")
        values.pop("wheel_speed_mode", None)
        pinned.discard("wheel_speed_mode")
        return

    if m_ex and w_set:
        raise FactorError(
            "cannot --without wheel_speed_mode while wheel_max_speed is set "
            "(coupled group; W needs a mode path)"
        )

    if m_set and not w_set:
        raise FactorError("wheel_speed_mode without wheel_max_speed: no target W")

    if w_set and not m_set:
        values["wheel_speed_mode"] = "damp"
        pinned.add("wheel_speed_mode")
        pinned.add("wheel_max_speed")


def validate_resolved(values: dict[str, Any], *, context: str = "") -> None:
    """Hard checks on a fully resolved factor dict."""
    prefix = f"{context}: " if context else ""
    motor = float(values.get("motor_strength_global", DEFAULT_MOTOR))
    volt = float(values.get("supply_voltage", DEFAULT_VOLTAGE))
    product = motor * volt
    if product < PRODUCT_FLOOR:
        raise FactorError(
            f"{prefix}motor_strength_global × supply_voltage = "
            f"{motor:g} × {volt:g} = {product:g} < {PRODUCT_FLOOR} "
            f"(resolved motor={motor:g}, voltage={volt:g})"
        )

    for name, val in values.items():
        row = REGISTRY.get(name)
        if row is None:
            continue
        if name == "wheel_speed_mode":
            if val not in WHEEL_MODES:
                raise FactorError(f"{prefix}wheel_speed_mode must be damp|v_nl, got {val!r}")
            continue
        if name == "wheel_max_speed":
            w = float(val)
            if not (33.0 <= w <= 35.0):
                raise FactorError(f"{prefix}wheel_max_speed {w:g} outside [33, 35]")
            continue
        if row.rand is not None and isinstance(val, (int, float)):
            lo, hi = row.rand
            if not (lo - 1e-12 <= float(val) <= hi + 1e-12):
                raise FactorError(f"{prefix}{name}={val:g} outside rand [{lo}, {hi}]")
        if row.choices is not None and val not in row.choices:
            raise FactorError(f"{prefix}{name}={val!r} not in {row.choices}")

    if "wheel_speed_mode" in values and "wheel_max_speed" not in values:
        raise FactorError(f"{prefix}wheel_speed_mode without wheel_max_speed")


def filter_overlays(
    overlays: dict[str, Any],
    case_id: str,
    case_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Drop keys the case already owns (rob / om / official)."""
    catalog = case_id.split("/", 1)[0] if case_id else ""
    if catalog == "official":
        catalog = "ob"
    out = dict(overlays)
    if catalog not in CASE_OWNED_PHYSICS_CATALOGS:
        return out
    spec = case_spec or {}
    for key in list(out):
        if key in CASE_OWNED_KEYS and (
            key in spec
            or key.replace("ramp_deg", "ramp") in spec
            or (key == "payload" and any(k.startswith("payload") for k in spec))
            or (key == "push" and ("push" in spec or "pushes" in spec))
        ):
            out.pop(key, None)
        elif key in CASE_OWNED_KEYS:
            out.pop(key, None)
        elif key not in ALLOWED_OVERLAY_KEYS and key in CASE_OWNED_KEYS:
            out.pop(key, None)
    return {k: v for k, v in out.items() if k in ALLOWED_OVERLAY_KEYS}


def resolve_part_b(
    *,
    profile: dict[str, Any] | None = None,
    with_: Iterable[str] | None = None,
    without: Iterable[str] | None = None,
    case_id: str = "",
    case_spec: dict[str, Any] | None = None,
) -> ResolvedFactors:
    """
    Resolve order: profile → --with/--without → wheel pin → (caller may Halton) → validate.
    """
    values: dict[str, Any] = dict(profile or {})
    pinned: set[str] = set()
    excluded: set[str] = set()
    notes: list[str] = []

    for tok in without or ():
        name = tok.strip().split("=", 1)[0]
        if name == "model":
            for n in ("act_lag_ms", "can_write_ms", "obs_delay_ms", "act_jitter_ms"):
                values.pop(n, None)
                excluded.add(n)
            continue
        if name not in REGISTRY and name not in WHEEL_GROUP:
            raise FactorError(f"unknown factor {name!r}")
        excluded.add(name)
        values.pop(name, None)
        if name == "wheel_max_speed":
            excluded.add("wheel_speed_mode")
            values.pop("wheel_speed_mode", None)

    overlays: dict[str, Any] = {}
    for tok in with_ or ():
        name, val = parse_with_token(tok)
        if name in excluded:
            raise FactorError(f"cannot --with {name}: already --without")
        overlays[name] = val
        pinned.add(name)

    if case_id:
        overlays = filter_overlays(overlays, case_id, case_spec)

    values.update(overlays)
    apply_wheel_coupling(values, pinned, excluded)
    for name in list(excluded):
        values.pop(name, None)

    validate_resolved(values)
    return ResolvedFactors(
        values=values,
        pinned=pinned,
        excluded=excluded,
        notes=notes,
        profile=dict(profile or {}),
    )


def _halton(index: int, dim_id: str) -> float:
    bases = {DIM_WHEEL_W: 2, DIM_WHEEL_MODE: 3}
    base = bases.get(dim_id, 5)
    n, f, r = index, 1.0, 0.0
    while n > 0:
        f /= base
        r += f * (n % base)
        n //= base
    return r


def sample_wheel_halton(index: int) -> tuple[float, str]:
    """Part B 2-D wheel coupling only (1-based Halton). Fuzz uses Sobol elsewhere."""
    if index < 1:
        raise FactorError("halton_index must be >= 1 (1-based convention)")
    u_w = _halton(index, DIM_WHEEL_W)
    u_mode = _halton(index, DIM_WHEEL_MODE)
    w = 33.0 + 2.0 * u_w
    w = min(35.0, max(33.0, w))
    mode = "damp" if u_mode < 0.5 else "v_nl"
    return w, mode


def make_sobol(d: int, seed: int):
    """Scrambled Sobol handle; remembers `seed` so sobol_unit can seek to raw index h."""
    from scipy.stats import qmc

    d = max(1, int(d))
    eng = qmc.Sobol(d=d, scramble=True, seed=int(seed))
    eng._xterra_seed = int(seed)  # type: ignore[attr-defined]
    eng._xterra_d = d  # type: ignore[attr-defined]
    return eng


def sobol_unit(engine, h: int, d: int | None = None) -> list[float]:
    """Unit-cube point at 0-based raw QMC index `h` (rejected draws advance h, not i)."""
    import numpy as np
    from scipy.stats import qmc

    seed = int(getattr(engine, "_xterra_seed", 0))
    d = max(1, int(d if d is not None else getattr(engine, "_xterra_d", 1)))
    eng = qmc.Sobol(d=d, scramble=True, seed=seed)
    if h > 0:
        eng.fast_forward(int(h))
    u = eng.random(1)[0]
    return [float(x) for x in np.asarray(u).ravel()[:d]]


def sample_factors_sobol(
    elig: list[str],
    u: list[float],
    *,
    aux_rng,
) -> dict[str, Any]:
    """Map unit-cube coords → factor values for eligible REGISTRY names (ordered).

    Wheel group consumes 2 dims (W then mode) when present; other numeric `rand`
    rows take 1 dim each; choice rows take 1 dim. Dict-style rand (payload/push in
    YAML) is not on REGISTRY — callers that need event draws use aux_rng.
    """
    values: dict[str, Any] = {}
    ui = 0

    def _u():
        nonlocal ui
        if ui >= len(u):
            return float(aux_rng.random())
        v = float(u[ui])
        ui += 1
        return v

    names = list(elig)
    draw_wheel = "wheel_max_speed" in names
    for name in names:
        if name in WHEEL_GROUP:
            continue
        row = REGISTRY.get(name)
        if row is None:
            continue
        if row.rand is not None:
            lo, hi = row.rand
            values[name] = lo + (hi - lo) * _u()
        elif row.choices:
            ch = list(row.choices)
            values[name] = ch[min(len(ch) - 1, int(_u() * len(ch)))]

    if draw_wheel:
        w = 33.0 + 2.0 * _u()
        w = min(35.0, max(33.0, w))
        mode = "damp" if _u() < 0.5 else "v_nl"
        values["wheel_max_speed"] = w
        values["wheel_speed_mode"] = mode
    return values


def randomize_valid(
    base: ResolvedFactors,
    n: int,
    *,
    master_seed: int = 0,
    eligible: Iterable[str] | None = None,
) -> list[ResolvedFactors]:
    """N valid Sobol-scramble samples. Raw index h advances on reject; valid i is sequential."""
    import numpy as np

    if n < 0:
        raise FactorError("n must be >= 0")
    elig = set(eligible) if eligible is not None else {
        name for name, row in REGISTRY.items() if row.rand is not None or row.choices
    }
    elig -= base.pinned
    elig -= base.excluded
    if "wheel_max_speed" in base.excluded or "wheel_max_speed" not in elig:
        elig -= WHEEL_GROUP
    elif "wheel_max_speed" in elig:
        elig.add("wheel_speed_mode")

    ordered = sorted(elig - WHEEL_GROUP)
    if "wheel_max_speed" in elig and "wheel_max_speed" not in base.pinned:
        ordered_dims = ordered + ["wheel_max_speed", "wheel_speed_mode"]
        d = len(ordered) + 2
    else:
        ordered_dims = ordered
        d = max(1, len(ordered))

    aux = np.random.default_rng([int(master_seed), 0xC9])
    eng = make_sobol(d, int(master_seed))

    kept: list[ResolvedFactors] = []
    h = 0
    max_attempts = max(1000, n * 50)
    attempts = 0
    rejects = 0
    last_err = ""
    while len(kept) < n and attempts < max_attempts:
        attempts += 1
        values = dict(base.values)
        try:
            u = sobol_unit(eng, h, d)
            drawn = sample_factors_sobol(ordered_dims, u, aux_rng=aux)
            values.update(drawn)
            apply_wheel_coupling(values, set(base.pinned), set(base.excluded))
            validate_resolved(values, context=f"sobol:h={h}")
            draw_meta: dict[str, Any] = {
                "qmc": "sobol_scramble",
                "qmc_index": h,
                "master_seed": master_seed,
                "i": len(kept) + 1,
                **{k: drawn[k] for k in drawn},
            }
            kept.append(
                ResolvedFactors(
                    values=values,
                    pinned=set(base.pinned),
                    excluded=set(base.excluded),
                    notes=list(base.notes),
                    profile=dict(base.profile),
                    draw=draw_meta,
                )
            )
        except FactorError as e:
            rejects += 1
            last_err = str(e)
        h += 1

    if len(kept) < n:
        raise FactorError(
            f"could only obtain {len(kept)}/{n} valid Sobol samples "
            f"(attempts={attempts}, rejects={rejects}, last={last_err!r})"
        )
    return kept


def wheel_params(w_max: float, mode: str) -> dict[str, float]:
    """Organiser 33–35 free-spin params (same equation as wheel_physics.py)."""
    w = float(w_max)
    if mode == "damp":
        b_w = max(0.005, (_TAU_STALL * (1.0 - w / _V_NL_DAMP) - _COULOMB0) / w)
        return {"wheel_v_nl": _V_NL_DAMP, "wheel_vnl_scale": 1.0, "wheel_b_w": float(b_w), "wheel_w_max": w}
    if mode == "v_nl":
        b_w = _B_W_VNL
        v_nl = _TAU_STALL * w / max(_TAU_STALL - _COULOMB0 - b_w * w, 0.05)
        return {
            "wheel_v_nl": float(v_nl),
            "wheel_vnl_scale": float(v_nl / _V_NL_DAMP),
            "wheel_b_w": b_w,
            "wheel_w_max": w,
        }
    raise FactorError(f"unknown wheel_speed_mode {mode!r}")
